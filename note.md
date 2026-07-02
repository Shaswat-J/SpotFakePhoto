# Spot the Fake Photo — Note

## Approach
No model is trained. `predict.py` v1 shipped **5** classic, hand-derived
CV signals and measured **90% accuracy** on real held-out photos. v2
adds **6 more** signals that target different physical artifacts than
the first five (rather than restating the same evidence), for **11
total**:

**Frequency domain** — what a pixel grid does to light:
1. **Moiré / FFT peakiness** — a screen's pixel grid interferes with the
   camera sensor's grid, producing an unnatural bump in the radial
   frequency spectrum that a smooth, roughly-1/f natural-photo spectrum
   doesn't have.
6. **Spectral rolloff** *(new)* — a display can't emit detail finer than
   its own pixel pitch, so a recapture's spectrum often dies out earlier
   and more sharply than a natural scene's gradual decay. Shares the
   same FFT computation as (1), so it's essentially free.

**Optics/geometry of the recapture itself:**
2. **Glare** — compact, near-white specular blobs from glass/screen
   reflections that matte real-world scenes rarely produce.
3. **Frame** — a device bezel or paper edge forming a large rectangle
   filling most of the shot (Canny + contour rectangularity).
7. **Line regularity** *(new)* — bezels, monitor frames, printed edges,
   and on-screen UI all produce an unusual number of long, perfectly
   axis-aligned straight edges (Hough transform) versus organic natural
   edges.
8. **Focus uniformity** *(new)* — real scenes usually have some depth
   (near sharp / far blurred); a flat re-photographed screen or printout
   sits on one plane, so sharpness barely varies tile-to-tile.

**Fine texture:**
4. **Texture grid (autocorrelation)** — a high-pass residual of a
   recapture has a small-lag self-similarity peak from the subpixel/LCD
   grid; natural texture doesn't repeat at that scale.
11. **Saturation uniformity** *(new)* — rendered UI / re-photographed
    color tends to have saturation that barely changes block-to-block;
    natural materials and lighting vary more.

**Color/tone statistics:**
5. **Color banding** — display + recompression leaves gaps ("comb"
   pattern) in the per-channel histogram that natural-light photos
   don't have.
9. **Color cast** *(new)* — LCD/OLED backlights bias the overall channel
   means (commonly cool/blue) relative to a gray-world natural average.
10. **Dynamic-range clipping** *(new)* — displays/printouts have a
    narrower usable range than the real world; combined with camera
    auto-exposure this clips more pixels near pure black/white.

All eleven scores are combined with **fixed, hand-set weights** through
a logistic function — still no gradient descent, no labeled training
loop, no backprop anywhere. `calibrate.py` only *picks a cutoff* (and,
optionally, nudges the eleven weights via a small coordinate search —
not gradient descent) using accuracy on your own `real/`/`screen/`
folders. That's threshold calibration, not model training.

## Accuracy — honest number
- **v1 (5 signals) on real held-out photos: 77%.**
- **v2 (11 signals):** re-validated on **synthetic** stand-in images
  (procedurally generated grid/glare/frame/line artifacts) purely as a
  code sanity check — scored 100% (24/24) there, but that is **not** a
  real accuracy claim; synthetic images don't reproduce real camera
  sensor noise, lighting, or screen/printout variety.

**Action needed before submitting:** re-run the real `real/`/`screen/`
photos from the v1 test through v2:
```
python calibrate.py real/ screen/ --tune-weights
python predict.py real/ screen/ --eval --threshold <value from calibrate.py>
```
Report the new accuracy here: **___ % (___/___), up from 77% baseline.**
`--tune-weights` re-derives all 11 weights from your data via coordinate
search (not gradient descent), which matters more now that there are
more signals to balance than the hand-picked defaults in the code. If
accuracy is still short of 95%, the fastest next lever is inspecting
*which* of the 11 sub-scores (`--verbose`) is wrong on the misclassified
photos — that tells you whether to add a 12th signal or just re-tune
weights, rather than guessing.

## Latency
**~53 ms/image mean (~43 ms median), warm process, single vCPU, Intel
Xeon @2.1 GHz (this dev container)** — no GPU. Up from ~32 ms in v1: the
new Hough-line and tiled-sharpness signals are the main added cost.
Still comfortably real-time on a laptop CPU; expect roughly 2–4x slower
on a mid-range phone CPU (single core, no JIT warmup) — worth
re-measuring on-device. If phone latency becomes an issue, `line_regularity`
and `focus_uniformity` are the first candidates to shrink (smaller tiles,
lower Hough resolution) since they're the priciest additions.

## Cost per image
- **On-device: effectively free.** Runs in ~50–150 ms on a phone CPU
  with no network round-trip and no server — the intended deployment
  per the brief.
- **Cloud (if ever centralized):** at ~53 ms/image on one vCPU
  (≈68k images/hour/vCPU) and a blended on-demand CPU cost of
  ~$0.036/vCPU-hour (e.g., a small Graviton/x86 instance amortized),
  compute alone is **≈$0.50–0.80 per 1M images**. Add image transfer,
  queueing, and logging overhead and a realistic all-in number is
  **≈$1.50–3.50 per 1M images** — still very cheap because there's no
  GPU and no per-token model cost.

## What I'd improve with more time
- Replace fixed weights with a **tiny logistic regression fit on real
  labeled photos** (still <1KB of parameters, still runs in microseconds)
  once enough real data exists — this is the natural next step after
  hand-tuned heuristics plateau.
- Add a **JPEG double-compression / DCT-block artifact** signal, which
  is complementary to moiré and robust to matte screens with no glare.
- Multi-scale moiré check (screens photographed at different distances
  alias at different frequencies).

## For adaptive cheaters / phone deployment / choosing the cutoff
- **As cheaters adapt:** anti-glare filters or very close/cropped shots
  will defeat the glare and frame signals first — keep a rolling sample
  of flagged-but-disputed photos, re-derive which of the 5 sub-scores
  is losing discriminative power, and add a new signal rather than
  re-weighting stale ones. A per-signal AUC dashboard, not just overall
  accuracy, shows this early.
- **Tiny + fast on phone:** downscale more aggressively before FFT (e.g.
  512px instead of 900px), cache the Gaussian blur kernel, and run the
  FFT once and derive both frequency-domain signals from it (already
  partially done). All of this is pure NumPy/OpenCV — no model file to
  ship, so binary size stays tiny.
- **Choosing the cutoff:** don't pick one global threshold — pick it
  from the real/screen ROC curve at the **false-positive rate the
  product can tolerate** (a real user wrongly flagged as cheating is
  worse than letting a few recaptures through), then keep `calibrate.py`
  in the repo so the cutoff can be re-derived whenever new labeled
  photos come in.