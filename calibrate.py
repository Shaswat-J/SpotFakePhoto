#!/usr/bin/env python3
"""
calibrate.py — pick a cutoff score using YOUR photos
======================================================
This does NOT train a model. predict.py's five heuristics and their
weights are fixed by hand. All this script does is:

  1. Run predict.py's feature extractor on every photo in real/ and screen/
  2. Sweep candidate cutoffs from 0..1 and report accuracy at each
  3. Print the cutoff that maximizes accuracy on your photos
  4. Optionally (--tune-weights) do a small local grid-search nudge on
     the 5 weights, an interpretable coordinate search - still not
     gradient-descent / backprop training, just seeing whether nudging
     one hand-picked weight up or down a little improves separation.

Usage:
    python calibrate.py real/ screen/
    python calibrate.py real/ screen/ --tune-weights
"""

import argparse
import itertools
import sys

import numpy as np

from predict import WEIGHTS, BIAS, combine, compute_features, _score_folder as _dummy  # noqa
import predict as P


def load_features(folder):
    import glob, os
    paths = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"):
        paths += glob.glob(os.path.join(folder, ext))
    feats = []
    for p in sorted(paths):
        try:
            feats.append((p, compute_features(p)))
        except Exception as e:
            print(f"  [skip] {p}: {e}", file=sys.stderr)
    return feats


def best_threshold(real_feats, screen_feats, weights, bias):
    real_scores = [combine(f, weights, bias) for _, f in real_feats]
    screen_scores = [combine(f, weights, bias) for _, f in screen_feats]
    candidates = sorted(set([round(s, 3) for s in real_scores + screen_scores] + [i / 100 for i in range(101)]))

    best_acc, best_t = -1, 0.5
    n = len(real_scores) + len(screen_scores)
    for t in candidates:
        correct = sum(1 for s in real_scores if s < t) + sum(1 for s in screen_scores if s >= t)
        acc = correct / n if n else 0
        if acc > best_acc:
            best_acc, best_t = acc, t
    return best_t, best_acc, real_scores, screen_scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("real_dir")
    ap.add_argument("screen_dir")
    ap.add_argument("--tune-weights", action="store_true",
                     help="small hand-interpretable coordinate search over the 5 weights")
    args = ap.parse_args()

    print("Extracting features (no training, just running the fixed heuristics)...")
    real_feats = load_features(args.real_dir)
    screen_feats = load_features(args.screen_dir)
    print(f"  real/:   {len(real_feats)} images")
    print(f"  screen/: {len(screen_feats)} images")
    if not real_feats or not screen_feats:
        print("Need at least one image in each folder.", file=sys.stderr)
        sys.exit(1)

    weights = dict(P.WEIGHTS)
    bias = P.BIAS

    if args.tune_weights:
        print(f"\nCoordinate search over {len(weights)} weights (not gradient descent)...")
        best_acc = -1
        for pass_num in range(4):  # a few passes over all weights; more weights -> more passes
            for key in weights:
                best_local = weights[key]
                for candidate in np.arange(max(0.0, weights[key] - 1.2), weights[key] + 1.25, 0.15):
                    trial = dict(weights)
                    trial[key] = float(candidate)
                    t, acc, _, _ = best_threshold(real_feats, screen_feats, trial, bias)
                    if acc > best_acc:
                        best_acc, best_local = acc, float(candidate)
                weights[key] = best_local
            print(f"  pass {pass_num+1}/4: best accuracy so far = {best_acc*100:.1f}%")
        print(f"\n  tuned weights: { {k: round(v,2) for k,v in weights.items()} }")

    threshold, acc, real_scores, screen_scores = best_threshold(real_feats, screen_feats, weights, bias)

    print(f"\nreal/   mean score = {np.mean(real_scores):.3f}   (want close to 0)")
    print(f"screen/ mean score = {np.mean(screen_scores):.3f}   (want close to 1)")
    print(f"\n>>> Best cutoff on your data: {threshold:.3f}")
    print(f">>> Accuracy at that cutoff:  {acc*100:.1f}%")
    print(f"\nUpdate predict.py's DEFAULT_THRESHOLD to {threshold:.3f}"
          + (" and WEIGHTS to the tuned values above." if args.tune_weights else "."))


if __name__ == "__main__":
    main()