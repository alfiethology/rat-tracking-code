"""Gaussian filter used in the selected m1_g1 method."""

import math


def gaussian_smooth(values: list[float], window_samples: int) -> list[float]:
    if len(values) < 2 or window_samples <= 1:
        return values.copy()
    window_samples = min(window_samples, 2 * len(values) - 1)
    if window_samples % 2 == 0:
        window_samples -= 1
    if window_samples <= 1:
        return values.copy()
    radius = window_samples // 2
    sigma = max(window_samples / 6.0, 0.5)
    kernel = [
        math.exp(-0.5 * (offset / sigma) ** 2) for offset in range(-radius, radius + 1)
    ]
    kernel_total = sum(kernel)
    kernel = [weight / kernel_total for weight in kernel]
    padded = [values[0]] * radius + values + [values[-1]] * radius
    return [
        sum(padded[index + offset] * weight for offset, weight in enumerate(kernel))
        for index in range(len(values))
    ]
