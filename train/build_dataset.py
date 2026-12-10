#!/usr/bin/env python3
"""Build the Hayai Inpaint Nano fine-tune TRIAL dataset.

Trial-only dataset. NO manga downloaded, NO Manga109 / AnimeText.
Only two sources:

  (a) SYNTHETIC backgrounds generated locally in this file. The flat /
      gradient / busy / photo_like generators are adapted from
      ~/workspace/kiuyha-lama-untapped/work/gen_inputs.py (same seeds,
      same construction); the screentone generator is extended here with
      parameterised period / dot size / angle / line / gradient tones.
  (b) REAL ART: 512x512 crops cut from already-cleaned chapter slices
      already on disk (Logging Out eye-sweep clean slices). The crop
      itself is the ground truth (it is already text-free); a synthetic
      5-regime mask is applied on top.

Masks follow the 5-regime generator described in the Hayai model card
(work/README.md): (1) dilated text/SFX RLEs, (2) vertical/horizontal
dialogue boxes, (3) thick free-form SFX brush strokes, (4) large
speech-bubble blocks, (5) tight glyph masks.

Per sample we store three files:
  <id>_gt.png    -- clean ground truth (512x512, or --size)
  <id>_mask.png  -- binary hole mask (255 = inpaint)
  <id>_input.png -- gt with the hole zeroed (black). This is exactly what
                   the model sees at inference: Hayai masks its img input
                   internally with (1 - hole_mask), so the ink that was
                   "removed" is never visible to the network; the mask is
                   the only record of where text was.
  manifest.json  -- one record per sample: source file, bg type,
                   mask regime, seed, mask coverage, art stats.

Usage:
  python3 build_dataset.py --out train/data --count 320 --size 512
  python3 build_dataset.py --out train/data_smoke --count 32 --size 256

Python: use ~/workspace/lama-onnx-test/venv (numpy/PIL/opencv present).
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_R = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_S = "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"

# ---------------------------------------------------------------------------
# word pools (local, no external text)
# ---------------------------------------------------------------------------
WORDS = ("THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG AND RUNS INTO THE "
         "DARK FOREST WHERE THE OLD KING SLEEPS BENEATH THE STONE").split()
SFX = ["KRAK!", "BOOM", "SLAM", "CRASH!", "BAM!", "WHAM!", "THUD",
       "SWOOSH", "CLANG", "ZAP!", "POW!", "DOOM", "RUMBLE", "HISS"]
LINES = ["THE QUICK BROWN", "FOX JUMPS OVER", "THE LAZY DOG",
         "WHAT ARE YOU DOING HERE", "I TOLD YOU TWICE", "RUN FOR IT",
         "THE DARK LORD HAS AWAKENED", "MEANWHILE IN THE CAPITAL",
         "SHE STOOD THERE THREE DAYS", "THE LINE WAS BROKEN"]

ART_GLOB_DEFAULT = ("/home/hatch/workspace/logging-out-eye-sweep-20261209"
                    "/ch*/*-clean*.png")

# ---------------------------------------------------------------------------
# background generators (adapted from kiuyha-lama-untapped/work/gen_inputs.py)
# ---------------------------------------------------------------------------

def bg_flat_white(n, rng):
    return np.full((n, n, 3), 255, np.uint8)


def bg_flat_black(n, rng):
    return np.full((n, n, 3), 18, np.uint8)


def bg_gradient(n, rng):
    x = np.linspace(0, 1, n, dtype=np.float32)
    y = np.linspace(0, 1, n, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)
    g = (200 + 55 * (0.6 * xx + 0.4 * yy)).astype(np.uint8)
    return np.stack([g, g, np.clip(g.astype(int) - 8, 0, 255).astype(np.uint8)], axis=2)


def bg_screentone(n, rng):
    """Parameterised screentone. Variants: dot grid (axis / 45deg),
    line tone, gradient-modulated dot size, crosshatch."""
    variant = rng.choice(["dots", "dots", "dots45", "lines", "grad_dots", "cross"])
    paper = int(rng.integers(238, 250))
    img = np.full((n, n, 3), paper, np.uint8)
    ink = int(rng.integers(45, 95))
    if variant in ("dots", "dots45"):
        step = int(rng.integers(4, 11))            # period 4..10 px
        r_lo = 1 if step <= 5 else 2
        r_hi = max(r_lo + 1, step // 2)
        if variant == "dots45":
            # draw on a larger canvas, rotate 45deg, centre-crop
            big = np.full((int(n * 1.5), int(n * 1.5), 3), paper, np.uint8)
            for yy in range(0, big.shape[0], step):
                for xx in range(0, big.shape[1], step):
                    r = int(rng.integers(r_lo, r_hi)) if ((xx // step) + (yy // step)) % 2 == 0 \
                        else int(rng.integers(r_lo, r_hi))
                    cv2.circle(big, (xx + step // 2, yy + step // 2), r, (ink, ink, ink), -1)
            m = cv2.getRotationMatrix2D((big.shape[1] / 2, big.shape[0] / 2), 45, 1.0)
            rot = cv2.warpAffine(big, m, (big.shape[1], big.shape[0]))
            off = (big.shape[0] - n) // 2
            return rot[off:off + n, off:off + n].copy()
        for yy in range(0, n, step):
            for xx in range(0, n, step):
                r = int(rng.integers(r_lo, r_hi))
                cv2.circle(img, (xx + step // 2, yy + step // 2), r, (ink, ink, ink), -1)
    elif variant == "lines":
        spacing = int(rng.integers(4, 9))
        angle = float(rng.uniform(0, 180))
        w = int(rng.integers(1, 3))
        length = int(n * 1.5)
        for k in range(-n, n * 2, spacing):
            x0 = k
            y0 = -n // 2
            x1 = int(x0 + length * math.cos(math.radians(angle)))
            y1 = int(y0 + length * math.sin(math.radians(angle)))
            cv2.line(img, (x0, y0), (x1, y1), (ink, ink, ink), w)
    elif variant == "grad_dots":
        # dot radius grows left->right (tone gradient), period fixed
        step = int(rng.integers(6, 9))
        for yy in range(0, n, step):
            for xx in range(0, n, step):
                t = xx / max(1, n - 1)              # 0..1 across
                r = 1 + int(round(t * (step // 2)))
                cv2.circle(img, (xx + step // 2, yy + step // 2), r, (ink, ink, ink), -1)
    else:  # crosshatch
        spacing = int(rng.integers(6, 11))
        for i in range(-n, 2 * n, spacing):
            cv2.line(img, (i, 0), (i + n, n), (ink, ink, ink), 1)
            cv2.line(img, (i + n, 0), (i, n), (ink + 25, ink + 25, ink + 25), 1)
    return img


def bg_busy(n, rng):
    img = bg_gradient(n, rng).copy()
    for _ in range(40):
        x0, y0 = rng.integers(0, n, 2)
        ln = rng.integers(60, 220)
        ang = rng.uniform(0, np.pi)
        x1 = int(x0 + ln * np.cos(ang))
        y1 = int(y0 + ln * np.sin(ang))
        cv2.line(img, (int(x0), int(y0)), (x1, y1),
                 (int(rng.integers(40, 140)),) * 3, int(rng.integers(1, 3)))
    cv2.ellipse(img, (int(n * 0.74), int(n * 0.27)), (90, 60), 25, 0, 360, (30, 30, 30), -1)
    cv2.circle(img, (int(n * 0.23), int(n * 0.74)), 55, (250, 250, 250), -1)
    cv2.circle(img, (int(n * 0.23), int(n * 0.74)), 55, (40, 40, 40), 3)
    for i in range(0, 120, 6):
        cv2.line(img, (330 + i, 330), (330 + i + 40, 450), (90, 90, 90), 1)
        cv2.line(img, (330 + i, 450), (330 + i + 40, 330), (120, 120, 120), 1)
    for yy in range(60, 180, 7):
        for xx in range(300, 460, 7):
            cv2.circle(img, (xx, yy), 2, (70, 70, 70), -1)
    noise = rng.normal(0, 6, img.shape).astype(np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def bg_photo_like(n, rng):
    img = np.zeros((n, n, 3), np.float32)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    img[:, :, 0] = 90 + 90 * (yy / n)
    img[:, :, 1] = 120 + 60 * (yy / n)
    img[:, :, 2] = 170 + 40 * (yy / n)
    sun = np.exp(-(((xx - 360) ** 2 + (yy - 110) ** 2) / (2 * 55.0 ** 2)))
    img += (sun[:, :, None] * np.array([30, 40, 70], np.float32))
    hills = 300 + 60 * np.sin(xx / 90.0) + 25 * np.sin(xx / 31.0)
    img[yy > hills] = np.array([40, 90, 60], np.float32)
    img[yy > 420] = np.array([110, 95, 70], np.float32)
    cv2.rectangle(img, (90, 260), (112, 430), (60, 45, 30), -1)
    cv2.circle(img, (100, 220), 70, (35, 80, 45), -1)
    noise = rng.normal(0, 7, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


SYNTH_BG = {
    "flat_white": bg_flat_white,
    "flat_black": bg_flat_black,
    "gradient": bg_gradient,
    "screentone": bg_screentone,
    "busy": bg_busy,
    "photo_like": bg_photo_like,
}

# ---------------------------------------------------------------------------
# mask generators: the 5 Hayai regimes
# ---------------------------------------------------------------------------

def _font(path, size):
    return ImageFont.truetype(path, max(8, int(size)))


def _ink_mask(n, draw_fn):
    """Draw black ink on a white canvas, return tight ink mask (0/255)."""
    canvas = Image.new("L", (n, n), 255)
    d = ImageDraw.Draw(canvas)
    draw_fn(d)
    arr = np.asarray(canvas)
    return (arr < 128).astype(np.uint8) * 255


def _dilate(mask, px):
    if px <= 0:
        return mask
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.dilate(mask, k)


def mask_dilated_text(n, rng, pyr):
    """Regime 1: text lines / SFX, tight glyph mask dilated 2-8px."""
    nlines = int(rng.integers(1, 4))
    size = int(rng.integers(20, 81) * pyr)
    dil = int(rng.integers(2, 9))
    use_sfx = rng.random() < 0.3
    lines = [rng.choice(SFX)] if use_sfx else \
        [rng.choice(LINES) for _ in range(nlines)]
    top = int(rng.integers(20, max(21, n - nlines * int(size * 1.4) - 20)))
    left = int(rng.integers(10, max(11, n // 3)))

    def draw(d):
        f = _font(FONT_B, size)
        y = top
        for ln in lines:
            d.text((left, y), ln, font=f, fill=0)
            y += int(size * 1.35)
    return _dilate(_ink_mask(n, draw), dil), {"lines": lines, "size": size, "dilate": dil}


def mask_dialogue_box(n, rng, pyr):
    """Regime 2: vertical or horizontal dialogue box (filled rounded rect)."""
    vertical = rng.random() < 0.35
    if vertical:
        w = int(rng.integers(90, 190) * pyr)
        h = int(rng.integers(220, 420) * pyr)
    else:
        w = int(rng.integers(220, 440) * pyr)
        h = int(rng.integers(90, 200) * pyr)
    x0 = int(rng.integers(10, max(11, n - w - 10)))
    y0 = int(rng.integers(10, max(11, n - h - 10)))
    rad = int(rng.integers(8, 30) * pyr)
    mask = np.zeros((n, n), np.uint8)
    cv2.rectangle(mask, (x0, y0), (x0 + w, y0 + h), 255, -1)
    # rounded corners: cut them back with circles is fiddly; use PIL instead
    pil = Image.new("L", (n, n), 0)
    ImageDraw.Draw(pil).rounded_rectangle([x0, y0, x0 + w, y0 + h],
                                          radius=rad, fill=255)
    return np.asarray(pil), {"orientation": "vertical" if vertical else "horizontal",
                             "box": [x0, y0, w, h]}


def mask_sfx_brush(n, rng, pyr):
    """Regime 3: thick free-form SFX brush strokes (random-walk polylines)."""
    strokes = int(rng.integers(1, 4))
    width = int(rng.integers(12, 41) * pyr)
    mask = np.zeros((n, n), np.uint8)
    for _ in range(strokes):
        x, y = int(rng.integers(40, n - 40)), int(rng.integers(40, n - 40))
        pts = [(x, y)]
        ang = rng.uniform(0, 2 * math.pi)
        for _ in range(int(rng.integers(4, 9))):
            ang += rng.uniform(-0.9, 0.9)
            step = int(rng.integers(30, 110) * pyr)
            x = int(np.clip(x + step * math.cos(ang), 15, n - 15))
            y = int(np.clip(y + step * math.sin(ang), 15, n - 15))
            pts.append((x, y))
        cv2.polylines(mask, [np.array(pts)], False, 255,
                      max(4, width), lineType=cv2.LINE_AA)
    if rng.random() < 0.4:  # sometimes a big SFX word rides the strokes
        extra, _ = mask_dilated_text(n, rng, pyr)
        mask = cv2.bitwise_or(mask, extra)
    # LINE_AA leaves grey fringe pixels; masks must be strictly binary
    return (mask > 127).astype(np.uint8) * 255, {"strokes": strokes, "width": width}


def mask_bubble_block(n, rng, pyr):
    """Regime 4: large speech-bubble block (ellipse / rounded rect + tail)."""
    kind = rng.choice(["ellipse", "roundrect"])
    w = int(rng.integers(200, 450) * pyr)
    h = int(rng.integers(140, 380) * pyr)
    x0 = int(rng.integers(10, max(11, n - w - 10)))
    y0 = int(rng.integers(10, max(11, n - h - 10)))
    pil = Image.new("L", (n, n), 0)
    d = ImageDraw.Draw(pil)
    if kind == "ellipse":
        d.ellipse([x0, y0, x0 + w, y0 + h], fill=255)
    else:
        d.rounded_rectangle([x0, y0, x0 + w, y0 + h],
                            radius=int(rng.integers(15, 40) * pyr), fill=255)
    # tail triangle
    tx, ty = x0 + int(w * rng.uniform(0.2, 0.8)), y0 + h
    tip = (int(np.clip(tx + rng.integers(-60, 60), 0, n - 1)),
           int(np.clip(ty + rng.integers(20, 60), 0, n - 1)))
    d.polygon([(tx - 18, ty), (tx + 18, ty), tip], fill=255)
    return np.asarray(pil), {"kind": kind, "box": [x0, y0, w, h]}


def mask_tight_glyph(n, rng, pyr):
    """Regime 5: tight glyph mask, no dilation (incl. single chars)."""
    if rng.random() < 0.25:
        lines = [rng.choice(["?", "!", "Á", "…", "H", "À"])]
        size = int(rng.integers(30, 71) * pyr)
    else:
        lines = [rng.choice(LINES) for _ in range(int(rng.integers(1, 3)))]
        size = int(rng.integers(16, 61) * pyr)
    top = int(rng.integers(20, max(21, n - len(lines) * int(size * 1.4) - 20)))
    left = int(rng.integers(10, max(11, n // 2)))

    def draw(d):
        f = _font(FONT_B, size)
        y = top
        for ln in lines:
            d.text((left, y), ln, font=f, fill=0)
            y += int(size * 1.35)
    return _ink_mask(n, draw), {"lines": lines, "size": size, "dilate": 0}


MASK_GEN = {
    "dilated_text": mask_dilated_text,
    "dialogue_box": mask_dialogue_box,
    "sfx_brush": mask_sfx_brush,
    "bubble_block": mask_bubble_block,
    "tight_glyph": mask_tight_glyph,
}
MASK_REGIMES = list(MASK_GEN)

# ---------------------------------------------------------------------------
# real-art pool
# ---------------------------------------------------------------------------

def load_art_pool(glob_pat):
    import glob as _glob
    files = []
    for p in sorted(_glob.glob(glob_pat)):
        try:
            with Image.open(p) as im:
                w, h = im.size
            if w >= 256 and h >= 256:
                files.append((p, w, h))
        except Exception:
            continue
    return files


def art_crop(pool, n, rng):
    """Random 512 (or n) crop from a random art file. Returns (gt_bgr, src, box)."""
    for _ in range(20):
        p, w, h = pool[int(rng.integers(0, len(pool)))]
        if w < n or h < n:
            continue
        x0 = int(rng.integers(0, w - n + 1))
        y0 = int(rng.integers(0, h - n + 1))
        img = cv2.imread(p)
        if img is None:
            continue
        crop = img[y0:y0 + n, x0:x0 + n]
        if crop.shape[:2] != (n, n):
            continue
        return crop, p, [x0, y0, n, n]
    raise RuntimeError("could not draw a usable art crop")


def art_stats(gray):
    """Cheap per-crop stats for the manifest: ink coverage + HF energy."""
    dark = float((gray < 110).mean())
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    hf = float(np.sqrt(gx ** 2 + gy ** 2).mean())
    return {"dark_frac": round(dark, 4), "grad_mean": round(hf, 2)}


# ---------------------------------------------------------------------------
# main build
# ---------------------------------------------------------------------------

def synth_bg_plan(count, screentone_share):
    """Background mix for the synthetic share. Screentone dominates."""
    n_st = int(round(count * screentone_share))
    rest = count - n_st
    others = {"flat_white": 0.25, "gradient": 0.25, "busy": 0.25,
              "flat_black": 0.125, "photo_like": 0.125}
    plan = {"screentone": n_st}
    assigned = 0
    for k, f in others.items():
        c = int(round(rest * f)) if k != "photo_like" else rest - assigned
        plan[k] = c
        assigned += c
    return plan


def build(out_dir, count, size, seed, screentone_share, real_share, art_glob):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    pyr = size / 512.0

    n_real = int(round(count * real_share))
    n_synth = count - n_real
    plan = synth_bg_plan(n_synth, screentone_share)
    synth_queue = [bg for bg, c in plan.items() for _ in range(c)]
    rng.shuffle(synth_queue)

    pool = load_art_pool(art_glob) if n_real > 0 else []
    if n_real > 0 and not pool:
        raise RuntimeError(f"no usable art files under {art_glob}")
    print(f"art pool: {len(pool)} files; synth plan: {plan}; real: {n_real}")

    manifest = []
    for i in range(count):
        s = np.random.default_rng(seed * 100003 + i)
        is_real = i < n_real
        if is_real:
            gt, src, box = art_crop(pool, size, s)
            bg_type = "real_art"
            stats = art_stats(cv2.cvtColor(gt, cv2.COLOR_BGR2GRAY))
            source = {"kind": "real_art", "file": src, "crop": box}
        else:
            bg_type = synth_queue[i - n_real]
            gt = SYNTH_BG[bg_type](size, s)
            stats = art_stats(cv2.cvtColor(gt, cv2.COLOR_BGR2GRAY))
            source = {"kind": "synthetic", "generator": f"build_dataset.bg_{bg_type}",
                      "file": "train/build_dataset.py"}

        regime = MASK_REGIMES[i % len(MASK_REGIMES)] if i < 10 else \
            MASK_REGIMES[int(s.integers(0, len(MASK_REGIMES)))]
        # keep hole coverage in [0.03, 0.30]; retry, re-rolling the regime
        # after 3 failed attempts (a stuck tight_glyph keeps drawing tiny
        # text); fall back to the attempt closest to the target interval.
        mask, minfo = None, None
        best = None  # (distance to [0.03, 0.30], mask, info, regime)
        for attempt in range(12):
            if attempt >= 3:
                regime = MASK_REGIMES[int(s.integers(0, len(MASK_REGIMES)))]
            m, info = MASK_GEN[regime](size, s, pyr)
            frac = float((m > 0).mean())
            if 0.03 <= frac <= 0.30:
                mask, minfo = m, info
                break
            dist = (0.03 - frac) if frac < 0.03 else (frac - 0.30)
            if best is None or dist < best[0]:
                best = (dist, m, info, regime)
        else:
            _, mask, minfo, regime = best
        hole_frac = float((mask > 0).mean())

        hole = mask > 0
        inp = gt.copy()
        inp[hole] = 0  # hole zeroed: exactly what the model sees (img*(1-mask))

        sid = f"{i:04d}"
        cv2.imwrite(str(out / f"{sid}_gt.png"), gt)
        cv2.imwrite(str(out / f"{sid}_mask.png"), mask)
        cv2.imwrite(str(out / f"{sid}_input.png"), inp)
        manifest.append({
            "id": sid,
            "size": size,
            "source": source,
            "bg_type": bg_type,
            "mask_regime": regime,
            "mask_info": minfo,
            "hole_frac": round(hole_frac, 4),
            "hole_px": int(hole.sum()),
            "art_stats": stats,
            "files": {"gt": f"{sid}_gt.png", "mask": f"{sid}_mask.png",
                      "input": f"{sid}_input.png"},
        })
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{count}", flush=True)

    (out / "manifest.json").write_text(json.dumps(
        {"info": {"count": count, "size": size, "seed": seed,
                  "screentone_share_synth": screentone_share,
                  "real_share": real_share,
                  "synth_bg_plan": plan,
                  "art_glob": art_glob,
                  "note": "TRIAL dataset: synthetic + previously-cleaned "
                          "chapter art only. NOT Manga109/AnimeText. "
                          "Results indicate direction only, not production numbers."},
         "samples": manifest}, indent=1))
    # summary table
    from collections import Counter
    print("bg counts:", dict(Counter(m["bg_type"] for m in manifest)))
    print("mask counts:", dict(Counter(m["mask_regime"] for m in manifest)))
    print("hole_frac: mean %.3f min %.3f max %.3f" % (
        np.mean([m["hole_frac"] for m in manifest]),
        min(m["hole_frac"] for m in manifest),
        max(m["hole_frac"] for m in manifest)))
    print("WROTE", out)
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--count", type=int, default=320)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--screentone-share", type=float, default=0.6,
                    help="fraction of SYNTHETIC samples with screentone bg")
    ap.add_argument("--real-share", type=float, default=0.375,
                    help="fraction of all samples from real chapter art")
    ap.add_argument("--art-glob", default=ART_GLOB_DEFAULT)
    a = ap.parse_args()
    build(a.out, a.count, a.size, a.seed, a.screentone_share,
          a.real_share, a.art_glob)


if __name__ == "__main__":
    main()
