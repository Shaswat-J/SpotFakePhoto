#!/usr/bin/env python3
"""
predict.py — Spot the Fake Photo (v2 — 11 heuristics)
========================================================
Given ONE image, output a single float in [0, 1]:
    0  -> looks like a REAL photo of a real thing
    1  -> looks like a PHOTO OF A SCREEN / PRINTOUT (a "recapture")

Usage:
    python predict.py some_image.jpg
    python predict.py some_image.jpg --verbose        # show each of the 11 signals
    python predict.py real/ screen/ --eval             # batch-score two folders + accuracy
    python predict.py some_image.jpg --threshold 0.55  # custom cutoff for the printed label

NO MODEL IS TRAINED. Every signal below is a classic, hand-derived
image-processing heuristic that exploits a physical artifact of
re-photographing a display or printout. v1 shipped 5 signals and scored
~77% on real photos; v2 adds 6 more that target artifacts the first
five don't touch, to push separation further without any labeled
training loop:

  Frequency-domain (what a pixel grid does to light):
    1. moire_score              - FFT radial-spectrum peakiness (pixel-grid aliasing)
    6. spectral_rolloff_score    - abrupt high-frequency cutoff (display's own resolution ceiling)

  Optics / geometry of the recapture itself:
    2. glare_score                - specular highlight blobs (glass/screen reflections)
    3. frame_score                  - a big rectangle framing the shot (bezel / paper edge)
    7. line_regularity_score         - many long, perfectly axis-aligned edges (bezel/UI grid)
    8. focus_uniformity_score         - sharpness barely varies across the frame (flat re-photographed plane)

  Fine texture:
    4. texture_grid_score               - small-lag autocorrelation peaks (subpixel grid repetition)
    11. saturation_uniformity_score      - color saturation is unnaturally uniform block-to-block (rendered UI/photo)

  Color / tone statistics:
    5. banding_score                       - posterization / quantization steps in color histograms
    9. color_cast_score                     - overall channel-mean imbalance (LCD/OLED backlight tint)
    10. dynamic_range_clip_score             - pixels clipped near pure black/white (limited display dynamic range)

The eleven scores are combined with FIXED, hand-set weights (see
WEIGHTS below) into a single 0-1 score via a logistic squashing
function. There is no gradient descent, no labelled training loop, no
backprop. The only thing `calibrate.py` does with your photos is pick
the decision CUTOFF (a single number) that best separates your two
folders - that's threshold *calibration* - or, optionally, nudge these
eleven weights with a small coordinate search, which is still just a
search over hand-defined heuristics, not model training.
"""

import argparse
import glob
import os
import sys
import time

import cv2
import numpy as np

# --------------------------------------------------------------------------
# Fixed, hand-set weights for combining the eleven heuristics.
# Starting points below are reasoned, not fit — RUN calibrate.py ON YOUR
# OWN real/screen PHOTOS to get numbers that actually reflect what fires
# on your camera + your test screens. That's the #1 lever for accuracy.
# --------------------------------------------------------------------------
WEIGHTS = {
    "moire": 2.3,
    "glare": 1.4,
    "frame": 1.2,
    "texture_grid": 1.8,
    "banding": 0.9,
    "spectral_rolloff": 1.6,
    "line_regularity": 1.3,
    "focus_uniformity": 1.0,
    "color_cast": 0.6,
    "dynamic_range_clip": 0.8,
    "saturation_uniformity": 0.9,
}
BIAS = -4.0            # shifts the logistic midpoint; see calibrate.py to re-fit
DEFAULT_THRESHOLD = 0.22

MAX_SIDE = 900          # resize longer edge to this many px before analysis (speed)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _load(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    h, w = img.shape[:2]
    scale = MAX_SIDE / max(h, w)
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return img, gray


def _radial_profile(mag):
    """Azimuthal (radial) average of a 2D magnitude spectrum, centered."""
    h, w = mag.shape
    cy, cx = h // 2, w // 2
    y, x = np.indices((h, w))
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2).astype(np.int32)
    r_max = r.max()
    tbin = np.bincount(r.ravel(), mag.ravel(), minlength=r_max + 1)
    nr = np.bincount(r.ravel(), minlength=r_max + 1)
    nr[nr == 0] = 1
    return tbin / nr


def _fft_profile(gray):
    """Shared FFT radial-energy profile used by moire_score AND spectral_rolloff_score
    (computed once per image so adding the rolloff signal costs ~0 extra FFTs)."""
    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)
    mag = np.log(np.abs(fshift) + 1.0)
    return _radial_profile(mag)


# --------------------------------------------------------------------------
# Signal 1: moire / periodic-aliasing peakiness in the frequency domain
# --------------------------------------------------------------------------
def moire_score(profile):
    n = len(profile)
    lo, hi = int(n * 0.08), int(n * 0.70)   # ignore DC blob and extreme high-freq noise
    band = profile[lo:hi]
    if len(band) < 10:
        return 0.0

    k = max(5, len(band) // 25)
    kernel = np.ones(k) / k
    baseline = np.convolve(band, kernel, mode="same")
    residual = band - baseline
    residual = residual[k:-k] if len(residual) > 2 * k else residual
    if len(residual) == 0:
        return 0.0

    peak = float(np.max(residual))
    spread = float(np.std(band)) + 1e-6
    score = peak / (spread * 4.0)
    return float(np.clip(score, 0.0, 1.0))


# --------------------------------------------------------------------------
# Signal 2: specular glare blobs (glass reflections off a screen)
# --------------------------------------------------------------------------
def glare_score(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    v, s = hsv[:, :, 2], hsv[:, :, 1]
    mask = ((v > 245) & (s < 40)).astype(np.uint8) * 255

    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    h, w = mask.shape
    img_area = h * w

    best = 0.0
    for i in range(1, num):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < 25:
            continue
        bw, bh = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        box_area = max(bw * bh, 1)
        compactness = area / box_area
        frac = area / img_area
        s_ = min(1.0, frac * 40.0) * min(1.0, compactness * 1.5)
        best = max(best, s_)
    return float(np.clip(best, 0.0, 1.0))


# --------------------------------------------------------------------------
# Signal 3: a big rectangle framing the shot (device bezel / paper edge)
# --------------------------------------------------------------------------
def frame_score(gray):
    h, w = gray.shape
    edges = cv2.Canny(gray.astype(np.uint8), 40, 120)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    img_area = h * w
    best = 0.0
    for c in contours:
        area = cv2.contourArea(c)
        if area < 0.35 * img_area:
            continue
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) < 4 or len(approx) > 6:
            continue
        x, y, bw, bh = cv2.boundingRect(approx)
        rectangularity = area / max(bw * bh, 1)
        s_ = (area / img_area) * rectangularity
        best = max(best, s_)
    return float(np.clip(best, 0.0, 1.0))


# --------------------------------------------------------------------------
# Signal 4: small-lag autocorrelation peaks (subpixel / moire grid repetition)
# --------------------------------------------------------------------------
def texture_grid_score(gray):
    h, w = gray.shape
    cy, cx = h // 2, w // 2
    half = min(128, cy, cx)
    if half < 32:
        return 0.0
    patch = gray[cy - half:cy + half, cx - half:cx + half]

    blur = cv2.GaussianBlur(patch, (0, 0), 2.0)
    hp = patch - blur

    f = np.fft.fft2(hp)
    power = np.abs(f) ** 2
    ac = np.fft.ifft2(power).real
    ac = np.fft.fftshift(ac)
    ac = ac / (ac.max() + 1e-6)

    cy2, cx2 = ac.shape[0] // 2, ac.shape[1] // 2
    ring_inner, ring_outer = 2, 16
    y, x = np.indices(ac.shape)
    r = np.sqrt((x - cx2) ** 2 + (y - cy2) ** 2)
    ring_mask = (r >= ring_inner) & (r <= ring_outer)
    if not ring_mask.any():
        return 0.0

    second_peak = float(np.max(ac[ring_mask]))
    return float(np.clip(second_peak, 0.0, 1.0))


# --------------------------------------------------------------------------
# Signal 5: color banding / posterization (display + recompression artifact)
# --------------------------------------------------------------------------
def banding_score(bgr):
    scores = []
    for ch in cv2.split(bgr):
        hist = cv2.calcHist([ch], [0], None, [256], [0, 256]).flatten()
        mid = hist[10:246]
        if mid.sum() < 1:
            continue
        occupied = mid > (mid.max() * 0.01)
        gaps = np.sum(~occupied)
        scores.append(gaps / len(mid))
    if not scores:
        return 0.0
    return float(np.clip(np.mean(scores) * 1.8, 0.0, 1.0))


# --------------------------------------------------------------------------
# Signal 6 (NEW): spectral rolloff — abrupt high-frequency cutoff
# A display can't emit detail finer than its own pixel pitch, and refocusing
# on it adds a touch of blur — so a recapture's spectrum often dies out
# earlier / more sharply than a natural scene's smoother 1/f decay.
# --------------------------------------------------------------------------
def spectral_rolloff_score(profile):
    n = len(profile)
    if n < 20:
        return 0.0
    ref = float(np.max(profile[: max(1, int(n * 0.05))]))  # near-DC reference level
    if ref <= 1e-6:
        return 0.0
    normalized = profile / ref

    floor = 0.12
    above = np.where(normalized > floor)[0]
    r_cut = int(above.max()) if len(above) else 0
    frac_cut = r_cut / n
    score = 1.0 - frac_cut   # energy dies out early -> higher score

    lo, hi = max(0, r_cut - 5), min(n - 1, r_cut + 5)
    if hi > lo:
        local_drop = float(normalized[lo] - normalized[hi])
        score += max(0.0, local_drop) * 0.3   # bonus for a sharp "knee" vs a gentle taper

    return float(np.clip(score, 0.0, 1.0))


# --------------------------------------------------------------------------
# Signal 7 (NEW): line regularity — many long, perfectly axis-aligned edges
# Bezels, monitor frames, printed page edges and on-screen UI all produce
# an unusual number of long horizontal/vertical straight lines compared
# with most natural scenes.
# --------------------------------------------------------------------------
def line_regularity_score(gray):
    h, w = gray.shape

    edges = cv2.Canny(gray.astype(np.uint8), 50, 150)

    min_len = 0.22 * max(h, w)

    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=60,
        minLineLength=min_len,
        maxLineGap=8
    )

    if lines is None:
        return 0.0

    count = 0

    for line in lines:

        line = np.asarray(line).flatten()

        if line.size != 4:
            continue

        x1, y1, x2, y2 = line

        length = np.hypot(x2 - x1, y2 - y1)

        if length < min_len:
            continue

        angle = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1))) % 180

        if angle < 4 or angle > 176 or abs(angle - 90) < 4:
            count += 1

    return float(np.clip(count / 6.0,0.0, 1.0))

# --------------------------------------------------------------------------
# Signal 8 (NEW): focus uniformity — sharpness barely varies across tiles
# Real scenes usually have some depth (near/far -> sharp/blurred). A
# recaptured flat screen or printout sits on one plane, so sharpness tends
# to be much more uniform across the frame.
# --------------------------------------------------------------------------
def focus_uniformity_score(gray):
    h, w = gray.shape
    ty, tx = 4, 4
    th, tw = h // ty, w // tx
    if th < 8 or tw < 8:
        return 0.0

    sharpness = []
    for iy in range(ty):
        for ix in range(tx):
            tile = gray[iy * th:(iy + 1) * th, ix * tw:(ix + 1) * tw]
            if tile.std() < 4:          # skip near-blank tiles (sky/wall) - they bias this metric
                continue
            lap = cv2.Laplacian(tile, cv2.CV_32F)
            sharpness.append(float(lap.var()))

    if len(sharpness) < 4:
        return 0.0
    arr = np.array(sharpness)
    mean = arr.mean()
    if mean < 1e-6:
        return 0.0
    cv_coef = arr.std() / mean
    score = 1.0 - min(1.0, cv_coef / 1.5)
    return float(np.clip(score, 0.0, 1.0))


# --------------------------------------------------------------------------
# Signal 9 (NEW): color cast — channel-mean imbalance from display backlight
# --------------------------------------------------------------------------
def color_cast_score(bgr):
    b, g, r = cv2.split(bgr.astype(np.float32))
    means = np.array([b.mean(), g.mean(), r.mean()])
    overall = means.mean() + 1e-6
    dev = float(np.std(means) / overall)
    return float(np.clip(dev * 6.0, 0.0, 1.0))


# --------------------------------------------------------------------------
# Signal 10 (NEW): dynamic-range clipping near pure black/white
# Displays and printouts have a narrower usable dynamic range than the
# real world; combined with camera auto-exposure this clips more often.
# --------------------------------------------------------------------------
def dynamic_range_clip_score(gray):
    hist = cv2.calcHist([gray.astype(np.uint8)], [0], None, [256], [0, 256]).flatten()
    total = hist.sum() + 1e-6
    clip_low = float(hist[:6].sum() / total)
    clip_high = float(hist[250:].sum() / total)
    return float(np.clip((clip_low + clip_high) * 4.0, 0.0, 1.0))


# --------------------------------------------------------------------------
# Signal 11 (NEW): saturation uniformity — flat, blocky color regions
# Rendered UI / re-photographed images tend to have color saturation that
# barely changes from one patch to the next; natural materials/lighting
# vary more.
# --------------------------------------------------------------------------
def saturation_uniformity_score(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1].astype(np.float32)
    h, w = s.shape
    ty, tx = 6, 6
    th, tw = h // ty, w // tx
    if th < 4 or tw < 4:
        return 0.0

    means = []
    for iy in range(ty):
        for ix in range(tx):
            tile = s[iy * th:(iy + 1) * th, ix * tw:(ix + 1) * tw]
            means.append(float(tile.mean()))
    arr = np.array(means)
    cv_coef = arr.std() / (arr.mean() + 1e-6)
    score = 1.0 - min(1.0, cv_coef / 0.9)
    return float(np.clip(score, 0.0, 1.0))


# --------------------------------------------------------------------------
# Combine
# --------------------------------------------------------------------------
def compute_features(path):
    bgr, gray = _load(path)
    profile = _fft_profile(gray)   # shared by moire + spectral_rolloff
    return {
        "moire": moire_score(profile),
        "glare": glare_score(bgr),
        "frame": frame_score(gray),
        "texture_grid": texture_grid_score(gray),
        "banding": banding_score(bgr),
        "spectral_rolloff": spectral_rolloff_score(profile),
        "line_regularity": line_regularity_score(gray),
        "focus_uniformity": focus_uniformity_score(gray),
        "color_cast": color_cast_score(bgr),
        "dynamic_range_clip": dynamic_range_clip_score(gray),
        "saturation_uniformity": saturation_uniformity_score(bgr),
    }


def combine(features, weights=WEIGHTS, bias=BIAS):
    z = bias + sum(weights[k] * features[k] for k in weights)
    return float(1.0 / (1.0 + np.exp(-z)))


def predict(path, weights=WEIGHTS, bias=BIAS):
    feats = compute_features(path)
    score = combine(feats, weights, bias)
    return score, feats


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def _score_folder(folder, weights, bias):
    paths = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"):
        paths += glob.glob(os.path.join(folder, ext))
    results = []
    for p in sorted(paths):
        try:
            score, _ = predict(p, weights, bias)
            results.append((p, score))
        except Exception as e:
            print(f"  [skip] {p}: {e}", file=sys.stderr)
    return results


def main():
    ap = argparse.ArgumentParser(description="Spot the Fake Photo - classic CV recapture detector (11 signals)")
    ap.add_argument("paths", nargs="+", help="image file, or two folders with --eval")
    ap.add_argument("--verbose", action="store_true", help="print each of the 11 sub-scores")
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="cutoff for REAL/SCREEN label")
    ap.add_argument("--eval", action="store_true", help="paths = <real_folder> <screen_folder>; report accuracy")
    args = ap.parse_args()

    if args.eval:
        if len(args.paths) != 2:
            print("With --eval, pass exactly two folders: real_folder screen_folder", file=sys.stderr)
            sys.exit(1)
        real_dir, screen_dir = args.paths
        t0 = time.perf_counter()
        real_results = _score_folder(real_dir, WEIGHTS, BIAS)
        screen_results = _score_folder(screen_dir, WEIGHTS, BIAS)
        elapsed = time.perf_counter() - t0
        n = len(real_results) + len(screen_results)

        correct = sum(1 for _, s in real_results if s < args.threshold)
        correct += sum(1 for _, s in screen_results if s >= args.threshold)
        acc = correct / n if n else 0.0

        print(f"real/   n={len(real_results)}   mean_score={np.mean([s for _, s in real_results]):.3f}" if real_results else "real/ empty")
        print(f"screen/ n={len(screen_results)}   mean_score={np.mean([s for _, s in screen_results]):.3f}" if screen_results else "screen/ empty")
        print(f"threshold={args.threshold}   accuracy={acc*100:.1f}%   ({correct}/{n})")
        print(f"avg latency ~{(elapsed / max(n,1)) * 1000:.1f} ms/image (this machine, batched)")
        return

    for path in args.paths:
        t0 = time.perf_counter()
        score, feats = predict(path, WEIGHTS, BIAS)
        ms = (time.perf_counter() - t0) * 1000
        label = "SCREEN" if score >= args.threshold else "REAL"
        if args.verbose:
            fstr = "\n  ".join(f"{k:>22}: {v:.3f}" for k, v in feats.items())
            print(f"{path}\n  {fstr}\n  -> score={score:.4f}  label={label}  ({ms:.1f} ms)")
        else:
            print(f"{score:.4f}")


if __name__ == "__main__":
    main()