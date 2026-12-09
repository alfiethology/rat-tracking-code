"""Selected Gaussian smoothing, interpolation and trial segmentation."""

import math
from collections import Counter
import numpy as np
from gaussian_filter import gaussian_smooth


def window_samples(fps, factor):
    if not all(math.isfinite(v) and v > 0 for v in (fps, factor)):
        raise ValueError("Invalid timing")
    samples = max(1, round(fps / factor))
    return samples + 1 if samples % 2 == 0 else samples


def smooth_block(rows):
    """A contiguous piece of one trial segment, or context only."""
    n = len(rows)
    points = np.full((n, 2), np.nan)
    sources = ["missing"] * n
    for i, row in enumerate(rows):
        if row["detected"].strip().lower() != "true":
            continue
        try:
            x, y = float(row["x_coord"]), float(row["y_coord"])
        except (ValueError, TypeError):
            continue
        if math.isfinite(x) and math.isfinite(y):
            points[i] = (x, y)
            sources[i] = "observed"
    known = np.flatnonzero(np.isfinite(points).all(axis=1))
    values = [("", "", "missing") for _ in rows]
    samples = window_samples(
        float(rows[0]["source_fps"]), float(rows[0]["recording_speed_factor"])
    )
    if len(known):
        a, b = int(known[0]), int(known[-1]) + 1
        indices = np.arange(a, b)
        interpolated = np.column_stack(
            [np.interp(indices, known, points[known, k]) for k in (0, 1)]
        )
        # Reuse the same implementation as the manuscript's reviewed pipeline.
        xs = gaussian_smooth(interpolated[:, 0].tolist(), samples)
        ys = gaussian_smooth(interpolated[:, 1].tolist(), samples)
        for j, (x, y) in enumerate(zip(xs, ys), a):
            source = sources[j] if sources[j] == "observed" else "interpolated"
            values[j] = (repr(float(x)), repr(float(y)), source)
    return values, samples


def smooth_rows(rows, segments):
    """Partition before interpolation; never borrow a different rat's point."""
    values = []
    stats = Counter()
    start = 0
    previous_key = None
    previous_frame = None
    for i in range(len(rows) + 1):
        if i < len(rows):
            row = rows[i]
            frame = int(row["frame_num"])
            active = tuple(
                j
                for j, s in enumerate(segments)
                if s["start_frame"] <= frame < s["end_frame_exclusive"]
            )
            if bool(active) != (row["is_scheduled_trial"].lower() == "true"):
                raise ValueError("Scheduled row and sidecar segments disagree")
            key = (
                row["video_name"],
                row["source_fps"],
                row["recording_speed_factor"],
                ("trial", active) if active else ("context", row["trial_ids"]),
            )
            boundary = i > 0 and (key != previous_key or frame != previous_frame + 1)
        else:
            boundary = True
        if boundary:
            result, samples = smooth_block(rows[start:i])
            values.extend(result)
            stats["blocks"] += 1
            stats[f"blocks_with_{samples}_sample_window"] += 1
            stats.update(source for _, _, source in result)
            start = i
        if i < len(rows):
            previous_key = key
            previous_frame = frame
    return values, dict(stats)
