#!/usr/bin/env python3
"""Smooth coordinates and label stops in a single trial segment."""

import argparse
import csv
import json
import math
from pathlib import Path

from smoothing import smooth_block
from stopping import stationary_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument(
        "--fps",
        type=float,
        default=None,
        help="Encoded/source video frames per second.",
    )
    parser.add_argument(
        "--recording-speed-factor",
        type=float,
        default=None,
        help="Real seconds per playback second; 25/12 for 2024 day 8.",
    )
    parser.add_argument(
        "--frame-duration-seconds",
        type=float,
        help="Optional constant real frame duration from reviewed clock anchors.",
    )
    args = parser.parse_args()
    timing = [v for v in [args.fps, args.recording_speed_factor] if v is not None]
    if args.frame_duration_seconds is not None:
        timing.append(args.frame_duration_seconds)
    if any(not math.isfinite(v) or v <= 0 for v in timing):
        parser.error("Timing values must be finite and positive.")
    if (
        args.input_csv.resolve() == args.output_csv.resolve()
        or args.output_csv.exists()
    ):
        parser.error("Choose a new output CSV; existing files are not overwritten.")
    with args.input_csv.open(newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        rows = list(reader)
    required = {"frame_num", "detected", "x_coord", "y_coord"}
    if required - set(fields) or not rows:
        parser.error(
            "Nonempty CSV required with frame_num, detected, x_coord, y_coord."
        )
    if any(None in row or None in row.values() for row in rows):
        parser.error(
            "Every CSV row must have the same number of columns as the header."
        )
    added = [
        "smoothed_x_coord",
        "smoothed_y_coord",
        "smoothing_input_source",
        "is_stationary",
        "stationary_bout_id",
        "corrected_x_coord",
        "corrected_y_coord",
    ]
    if set(fields) & set(added):
        parser.error("Input already contains processing output columns.")
    # Refuse mixed trials/videos rather than silently smoothing between them.
    for key in [
        "trial_id",
        "video_name",
        "source_fps",
        "recording_speed_factor",
        "clock_aligned_frame_duration_s",
        "segment_number",
        "trial_ids",
        "rat_names",
    ]:
        if key in fields and len({r[key] for r in rows}) > 1:
            parser.error(f"Input must be one segment with constant {key}.")
    # Read timing from the file, or use the supplied values.
    for column, option, fallback in [
        ("source_fps", "fps", 25),
        ("recording_speed_factor", "recording_speed_factor", 1),
        ("clock_aligned_frame_duration_s", "frame_duration_seconds", None),
    ]:
        supplied = getattr(args, option)
        recorded = rows[0].get(column, "").strip()
        if recorded:
            try:
                value = float(recorded)
            except ValueError:
                parser.error(f"{column} must be a number.")
            if not math.isfinite(value) or value <= 0:
                parser.error(f"{column} must be finite and positive.")
            if supplied is not None and not math.isclose(supplied, value, rel_tol=1e-8):
                parser.error(f"Command-line timing disagrees with {column} in the CSV.")
            supplied = value
        setattr(args, option, supplied if supplied is not None else fallback)
    try:
        frames = [int(r["frame_num"]) for r in rows]
    except (TypeError, ValueError):
        parser.error("Frame numbers must be whole numbers.")
    if any(frame < 0 for frame in frames):
        parser.error("Frame numbers cannot be negative.")
    if any(r["detected"].strip().lower() not in ("true", "false") for r in rows):
        parser.error("detected must be true or false.")
    if any(b <= a for a, b in zip(frames, frames[1:])):
        parser.error("Frame numbers must be strictly increasing.")
    duration = args.frame_duration_seconds or args.recording_speed_factor / args.fps
    real_fps = 1 / duration
    factor = duration * args.fps
    starts = (
        [0]
        + [i for i in range(1, len(rows)) if frames[i] != frames[i - 1] + 1]
        + [len(rows)]
    )
    bout_count = 0
    for start, end in zip(starts, starts[1:]):
        block = rows[start:end]
        prepared = [
            dict(r, source_fps=str(args.fps), recording_speed_factor=str(factor))
            for r in block
        ]
        smoothed, _ = smooth_block(prepared)
        points = [(float(x), float(y)) if x and y else None for x, y, _ in smoothed]
        corrected, ids, bouts = stationary_path(points, real_fps, frames[start:end])
        for index, row in enumerate(block):
            x, y, origin = smoothed[index]
            cx, cy = corrected[index]
            row.update(
                smoothed_x_coord=x,
                smoothed_y_coord=y,
                smoothing_input_source=origin,
                is_stationary=str(bool(ids[index])).lower()
                if points[index] is not None
                else "",
                stationary_bout_id=str(bout_count + int(ids[index]))
                if ids[index]
                else "",
                corrected_x_coord="" if cx is None else repr(cx),
                corrected_y_coord="" if cy is None else repr(cy),
            )
        bout_count += len(bouts)
        print(
            f"Processed block {start + 1}-{end}/{len(rows)}; {len(bouts)} stops",
            flush=True,
        )
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields + added)
        writer.writeheader()
        writer.writerows(rows)
    print(
        json.dumps(
            dict(
                rows=len(rows),
                stationary_bouts=bout_count,
                real_fps=real_fps,
                output=str(args.output_csv),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
