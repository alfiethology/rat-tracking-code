"""Candidate stop detection and final settings used in the study."""

import math
import statistics
from stationary_logic import local_drift_bouts, continuous_freeze

STOP = dict(
    radius_px=14.0,
    window_seconds=0.9,
    minimum_bout_seconds=0.25,
    drift_window_seconds=2.0,
    maximum_drift_px_s=1.5,
    minimum_drift_straightness=0.9,
    transition_seconds=0.5,
)


def stationary_path(points, fps, frames):
    half = max(1, round(STOP["window_seconds"] * fps / 2))
    flags = []
    for i in range(len(points)):
        part = points[max(0, i - half) : i + half + 1]
        if len(part) < max(3, half) or any(p is None for p in part):
            flags.append(False)
            continue
        anchor = tuple(statistics.median(p[k] for p in part) for k in (0, 1))
        flags.append(max(math.dist(p, anchor) for p in part) <= STOP["radius_px"])
    bouts = local_drift_bouts(
        points,
        flags,
        fps,
        STOP["radius_px"],
        STOP["minimum_bout_seconds"],
        drift_window_s=STOP["drift_window_seconds"],
        maximum_drift_px_s=STOP["maximum_drift_px_s"],
        minimum_drift_straightness=STOP["minimum_drift_straightness"],
    )
    ids = [""] * len(points)
    for j, (a, b) in enumerate(bouts, 1):
        ids[a : b + 1] = [str(j)] * (b - a + 1)
    corrected = continuous_freeze(
        points, ids, fps, release_seconds=STOP["transition_seconds"], frames=frames
    )
    for a, b in bouts:
        if any(p != corrected[a] for p in corrected[a : b + 1]):
            raise AssertionError("Within-stop point moved")
    return corrected, ids, bouts
