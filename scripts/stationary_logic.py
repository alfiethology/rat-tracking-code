"""Selected drift rejection and continuous stationary correction."""

import math
from statistics import median


def continuous_freeze(points, bout_ids, fps, release_seconds=0.5, frames=None):
    """Freeze at entry; cubic Hermite bridges give zero boundary velocity.

    Only moving samples within 0.5s of a stop/start are replaced. Overlapping
    bridges use one rest-to-rest curve. No bridge crosses missing data or gaps.
    """
    if len(points) != len(bout_ids):
        raise ValueError("Points and bout IDs must have equal length")
    if fps <= 0 or release_seconds <= 0:
        raise ValueError("FPS and release duration must be positive")
    count = max(1, math.ceil(fps * release_seconds))
    valid = [
        p is not None and all(v is not None and math.isfinite(v) for v in p)
        for p in points
    ]
    result = [tuple(p) if good else (None, None) for p, good in zip(points, valid)]
    blocks = []
    start = None
    for i in range(len(points) + 1):
        good = i < len(points) and valid[i]
        gap = (
            good
            and start is not None
            and frames is not None
            and frames[i] != frames[i - 1] + 1
        )
        if start is not None and (not good or gap):
            blocks.append((start, i))
            start = None
        if good and start is None:
            start = i

    def bridge(a, b, left_velocity, right_velocity):
        length = b - a
        p0, p1 = result[a], result[b]
        for j in range(a + 1, b):
            t = (j - a) / length
            h00 = 2 * t**3 - 3 * t**2 + 1
            h10 = t**3 - 2 * t**2 + t
            h01 = -2 * t**3 + 3 * t**2
            h11 = t**3 - t**2
            result[j] = tuple(
                h00 * p0[k]
                + h10 * length * left_velocity[k]
                + h01 * p1[k]
                + h11 * length * right_velocity[k]
                for k in range(2)
            )

    for lo, hi in blocks:
        i = lo
        while i < hi:
            if not bout_ids[i]:
                i += 1
                continue
            end = i + 1
            while end < hi and bout_ids[end] == bout_ids[i]:
                end += 1
            result[i:end] = [tuple(points[i])] * (end - i)
            i = end

        def velocity(index):
            a = max(lo, index - 1)
            b = min(hi - 1, index + 1)
            return (
                tuple((points[b][k] - points[a][k]) / (b - a) for k in range(2))
                if b > a
                else (0.0, 0.0)
            )

        i = lo
        while i < hi:
            if bout_ids[i]:
                i += 1
                continue
            end = i + 1
            while end < hi and not bout_ids[end]:
                end += 1
            left = i > lo and bool(bout_ids[i - 1])
            right = end < hi and bool(bout_ids[end])
            if left and right and end - (i - 1) <= 2 * count:
                bridge(i - 1, end, (0.0, 0.0), (0.0, 0.0))
            else:
                if left:
                    b = min(end - 1, i - 1 + count)
                    bridge(i - 1, b, (0.0, 0.0), velocity(b))
                if right:
                    a = max(i, end - count)
                    bridge(a, end, velocity(a), (0.0, 0.0))
            i = end
    return result


def local_drift_bouts(
    points,
    candidates,
    fps,
    radius,
    minimum_s=0.25,
    drift_window_s=2.0,
    maximum_drift_px_s=1.5,
    minimum_drift_straightness=0.9,
):
    """Preserve quiet prefixes, with a local drift check inside candidate runs.

    A departing point ends a fixed-anchor bout rather than invalidating its
    history. No further anchor is started in that same uninterrupted run.
    Coherent net translation over a centred window inside a run rejects drift.
    These thresholds define an operational state, not biological ground truth.
    """
    if len(points) != len(candidates):
        raise ValueError("Points and flags must have equal length")
    if not all(
        math.isfinite(v) and v > 0
        for v in (fps, radius, minimum_s, drift_window_s, maximum_drift_px_s)
    ):
        raise ValueError("Parameters must be finite and positive")
    if not 0 < minimum_drift_straightness <= 1:
        raise ValueError("Straightness must be in (0,1]")
    minimum = max(2, math.ceil(minimum_s * fps))
    half = max(1, round(drift_window_s * fps / 2))
    flags = [
        bool(flag) and p is not None and all(math.isfinite(v) for v in p)
        for p, flag in zip(points, candidates)
    ]
    guarded = [False] * len(points)
    start = None
    for i, flag in enumerate(flags + [False]):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            travel = [0.0]
            for k in range(start + 1, i):
                travel.append(travel[-1] + math.dist(points[k - 1], points[k]))
            for j in range(start, i):
                a = max(start, j - half)
                b = min(i - 1, j + half)
                if b - a < minimum - 1:
                    continue
                net = math.dist(points[a], points[b])
                path = travel[b - start] - travel[a - start]
                net_speed = net / ((b - a) / fps)
                straightness = net / path if path > 1e-12 else 0.0
                drifting = (
                    net_speed >= maximum_drift_px_s - 1e-9
                    and straightness >= minimum_drift_straightness
                )
                guarded[j] = not drifting
            start = None
    bouts = []
    start = None
    for i, flag in enumerate(guarded + [False]):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            if i - start >= minimum:
                anchor = tuple(
                    median(p[k] for p in points[start : start + minimum])
                    for k in (0, 1)
                )
                end = start
                while end < i and math.dist(points[end], anchor) <= radius:
                    end += 1
                if end - start >= minimum:
                    bouts.append((start, end - 1))
                # Deliberately skip any remaining part of this guarded run;
                # repeated re-anchoring would turn slow travel into fake stops.
            start = None
    return bouts
