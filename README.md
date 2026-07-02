# Spot the Fake Photo

Classic computer-vision recapture detector — **no trained model**.
See `note.md` for the write-up (approach, honest accuracy caveat, latency, cost).

## Setup
```bash
pip install opencv-python-headless numpy
```

## 1. Collect your data
Take ~50 real photos and ~50 screen/printout recapture photos with your
phone, and put them here:
```
real/
screen/
```
(`sample_data/real` and `sample_data/screen` contain synthetic
placeholder images used only to sanity-check the code — replace with
your real phone photos before reporting any accuracy number.)

## 2. Score a single image
```bash
python predict.py path/to/image.jpg
# -> 0.7777   (0 = real, 1 = screen)

python predict.py path/to/image.jpg --verbose
# shows each of the 5 sub-scores + latency
```

## 3. Pick a cutoff on your own data (calibration, not training)
```bash
python calibrate.py real/ screen/
# prints the accuracy-maximizing threshold on YOUR photos
```

## 4. Evaluate accuracy on your two folders
```bash
python predict.py real/ screen/ --eval --threshold <value from step 3>
```

## Files
- `predict.py` — the one-line predictor (`python predict.py img.jpg -> 0.xx`). Self-contained, fixed heuristics.
- `calibrate.py` — sweeps a decision threshold (and optionally weights) against your `real/`/`screen/` folders.
- `note.md` — the required half-page report.
- `gen_synthetic.py` / `sample_data/` — synthetic images used only to smoke-test the pipeline runs end-to-end; **not** a substitute for real accuracy numbers.
