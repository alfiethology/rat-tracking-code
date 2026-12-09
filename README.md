# Rat tracking

Code used to train the rat-centre model, smooth its coordinates and identify stops.

## Install

Use Python 3.12. For GPU training, install a CUDA-compatible version of PyTorch,
then install the requirements:

```bash
python -m pip install -r requirements.txt
```

Smoothing and stopping only need NumPy. Training used Ultralytics 8.4.115.

## Prepare the training data

Put the labelled images and matching LabelMe JSON files in
`centre_test_labelled_frames/`. Run these commands from the repository folder:

```bash
python scripts/splitting_pose_to_train_val.py \
  --origin_paths centre_test_labelled_frames \
  --output_paths models/model_rat_centre_pose2 \
  --split_train_ratios 80 --skeleton_label rat_centre \
  --class_name rat --keypoint_names rat_centre --seed 42
```

The study used 219 training images and 55 validation images. Their original
split is listed in `training_records/split_manifest.csv`. Use the same input
files to reproduce that split.

## Train the model

Put the pretrained `yolo26l-pose.pt` weights in `models/`, then run:

```bash
python -u scripts/training_pose.py \
  --model models/yolo26l-pose.pt \
  --data models/model_rat_centre_pose2/data.yaml \
  --epochs 600 --imgsz 928 --batch 16 --patience 50 \
  --optimizer AdamW --lr0 0.0001 --workers 8 \
  --project runs/pose --name rat_centre_pose-3
```

Use the options above: some script defaults differ from the study settings.
Training on an NVIDIA GeForce RTX 5090 took about 15 minutes and stopped at epoch
228. The best model was saved at epoch 178. Settings and results are in
`training_records/`.

## Smooth coordinates and identify stops

Use one CSV per trial segment, with these columns:

| Column | Contents |
| --- | --- |
| `frame_num` | Source frame number, in increasing order |
| `detected` | `true` or `false` |
| `x_coord` | Horizontal position in pixels; blank if missing |
| `y_coord` | Vertical position in pixels; blank if missing |

Try the example:

```bash
python scripts/process_coordinates.py \
  --input-csv examples/coordinates.csv \
  --output-csv outputs/processed.csv --fps 25
```

The output adds smoothed positions, stop labels and corrected positions. Existing
files are not overwritten. Separate trials and recording segments before running
this command. Frame-number gaps are handled separately.

For accelerated 2024 day-8 footage, add
`--recording-speed-factor 2.0833333333333335` (25/12).
For a segment with reviewed clock timing, use `--frame-duration-seconds VALUE`:
real segment duration divided by its encoded frame count. This overrides the
speed factor. Timing is read from CSV metadata when present; command-line values
must agree with it.

## Settings used

- Fill gaps between detections by linear interpolation, with no maximum gap
  length. Leave missing positions at the start and end unfilled.
- Smooth with a centred one-second Gaussian window, without median filtering
  (`m1_g1`). Round the window to an odd sample count, use sigma = window/6
  (at least 0.5 samples), and repeat endpoint positions at the edges.
  Short sequences use a smaller window.
- Find candidate stops using a 14-pixel radius and a centred 0.9-second window.
- Reject steady drift using a two-second window, a net speed of at least
  1.5 pixels/s and straightness of at least 0.9.
- Keep stops lasting at least 0.25 seconds. End a stop when the position leaves
  its initial reference radius.
- Hold each accepted stop at its entry position. Smooth the stop/start transitions
  over up to 0.5 seconds using cubic Hermite curves.

These methods use frames before and after each position. Thresholds are in source
pixels and were selected for these recordings.

## Files

The Python scripts are in `scripts/`. `provenance.json` lists their original
sources. `verification.json` records comparisons with the original code.
`examples/coordinates.csv` contains made-up coordinates for testing.

The study functions have been reformatted for readability. The CSV command was
added to make them easier to run outside the original project. The training
scripts retain their original behaviour. Current source copies are included;
training records alone cannot establish the exact historical script versions.

This folder covers training, smoothing and stopping. It does not include the
annotation app, video tracking, statistical analyses, data or model weights.
