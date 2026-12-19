# lane_seg: road-marking segmentation for rover1

Pilot work on finding painted road markings (white lines, yellow dashes, pedestrian crossings) in the floor strip of the rover's camera image, with uncertainty, on limited hardware. The output is meant to feed the BEV (bird's-eye view) and the Nav2 costmap so the rover can stay on the road.

**Status: setup stage.** The scripts below exist, but no model has been trained or scored yet and `train.py` has not been run end to end. Results tables further down are empty on purpose.

## What is here

| File | What it does |
|---|---|
| `frames_tool.py` | `extract`: pulls every Nth frame from a ROS 2 mcap bag into PNGs and writes `index.csv` (time, sharpness, brightness). `select`: picks a time-split subset (train/val/test) from those frames. |
| `contact_sheet.py` | Crops the floor strip of many frames and tiles them into a few big images, so frames can be reviewed and chosen quickly. |
| `train.py` | Fine-tunes SegFormer-B0 on the floor strip and scores it on val/test. Baseline model. |

## Data (not in this repo)

Images, masks and frames are photos of the lab and arena, and this repo is public, so they are shared separately (Drive link: ask the authors). `.gitignore` keeps `data/`, `frames_all/`, `runs/`, `preview/`, `split*.csv`, zips and model weights out of git.

Layout expected by `train.py`:

```
~/data/images/{train,val,test}/frame_XXXXX.png     original frames (640x480)
~/data/masks/{train,val,test}/frame_XXXXX.png      single-channel masks, same file names
```

Mask values:

| Value | Class |
|---|---|
| 0 | floor / other (anything not painted, including boards and glare) |
| 1 | white_marking (lines, arrows) |
| 2 | yellow_marking (dashes) |
| 3 | crossing (painted as one block over the stripes) |

## The crop rule (important)

The model only sees the floor strip: crop from 65% of the image height down, then resize 2x (640x480 becomes 1280x336). This is the `strip()` function at the top of `train.py`. **Masks are drawn on this exact crop**, so anything that loads the data must reuse `strip()` and not write its own crop, or masks will not line up with images.

## Split rules

- One shared split (`split_v1.csv`), made by time segment of the recording and not at random. Nearby frames look almost the same, so random splits leak.
- Test frames are never used for choosing settings. Use val for that (stopping point, temperature, etc.), and look at test once at the end.
- New data from later sessions is added as new sets (`train_add`, `test_new`), split by whole session. The v1 test set stays fixed.
- Record the split version and training-set version with every result.

## Setup

```
python3 -m venv wbenv && source wbenv/bin/activate
pip install mcap mcap-ros2-support opencv-python numpy
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install transformers pillow scikit-learn
```

## Usage

Extract candidate frames from a recording, then review them:

```
python frames_tool.py extract ~/wb_bag --topic /camera/camera/color/image_raw --out ~/frames_all --every 10
python contact_sheet.py ~/frames_all --out ~/sheets --top 0.65
```

Do not re-extract into the same folder with different settings: frame numbers would shift and every label and split file would point to different frames.

Train and score (first run downloads the SegFormer-B0 starting weights, so it needs internet):

```
python train.py --data ~/data --out ~/runs/b0_v1 --steps 400
python train.py --data ~/data --out ~/runs/b0_v1 --steps 0 --test
```

The second command writes `metrics.csv` and overlay pictures to `~/runs/b0_v1/preview/`. Look at the pictures before trusting the numbers.

## Scores

- **Strict IoU** per class.
- **Tolerant F1**: a predicted pixel counts as correct if it is within `--tol` pixels (default 3, on the 2x strip) of a labelled pixel, and the same for missed pixels. Lines are only a few pixels wide and hand-painted masks wobble by a few pixels, so strict IoU alone punishes small offsets that a person would call correct. The best checkpoint is chosen by tolerant F1 on val.

Report both. Planned extra metrics for the uncertainty work: error-detection AUROC, ECE, and milliseconds per frame.

## Results

Filled in as experiments finish.

| Model | Uncertainty | Split / train set | Strict IoU (white / yellow / crossing) | Tolerant F1 | AUROC | ECE | ms per frame (device) | Seed | Run by |
|---|---|---|---|---|---|---|---|---|---|
| HSV threshold | none | split_v1 | TBD | TBD | n/a | n/a | TBD | n/a | |
| SegFormer-B0 | max-softmax | split_v1 | TBD | TBD | TBD | TBD | TBD | 0 | |

## Known limitations

- Very small dataset: about 30 labelled frames from one arena and one repeated route, so roughly 12 to 15 independent training views. This is a pilot and results should be described that way.
- Test frames come from one continuous stretch of the recording, so they are correlated.
- Camera geometry (mount height, tilt, lens) is specific to rover1. Rover 2 uses a different camera and mount and needs its own calibration and test data.
- Floor is glossy, so reflections and glare resemble markings. Brightness robustness is untested so far.
- Lighting, exposure and the camera settings used for each recording should be noted when new data is added.

