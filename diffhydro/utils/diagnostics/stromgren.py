"""Geometry diagnostics for three-dimensional Stromgren tests.

The analytic Stromgren solution is a photon/ion number balance.  Its natural
numerical counterpart is therefore the volume-equivalent ionized radius, not
the position of an arbitrary contour.  The latter is still useful for
measuring grid anisotropy, so this module reports both quantities explicitly.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np


def volume_equivalent_radius(x_hii: np.ndarray, cell_width: float) -> float:
    """Return ``(3 int(x_HII dV) / 4 pi)**(1/3)``.

    This is the report-reference radius.  It is directly proportional to the
    total number of ionized hydrogen atoms and remains meaningful when an
    ionization front spans several cells.
    """
    field = np.clip(np.asarray(x_hii, dtype=np.float64), 0.0, 1.0)
    volume_ionized = float(field.sum()) * float(cell_width) ** 3
    return float((3.0 * volume_ionized / (4.0 * np.pi)) ** (1.0 / 3.0))


def _one_sided_contour_radius(values: np.ndarray, threshold: float, cell_width: float) -> float:
    """Linearly interpolate the first outward crossing of ``threshold``."""
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0 or not np.isfinite(values[0]) or values[0] < threshold:
        return float("nan")
    below = np.flatnonzero(values < threshold)
    if below.size == 0:
        return float((values.size - 1) * cell_width)
    index = int(below[0])
    if index == 0:
        return float("nan")
    inner, outer = values[index - 1], values[index]
    denominator = inner - outer
    fraction = 0.0 if abs(denominator) < np.finfo(float).tiny else (inner - threshold) / denominator
    fraction = float(np.clip(fraction, 0.0, 1.0))
    return float((index - 1 + fraction) * cell_width)


def directional_radius_50(
    x_hii: np.ndarray,
    cell_width: float,
    center: Iterable[int],
    threshold: float = 0.5,
) -> tuple[float, float, float]:
    """Return the x, y and z radii of the ``x_HII == threshold`` contour.

    Each axis value is the mean of positive and negative half-axis crossings.
    A value is ``nan`` if the source cell itself is below the threshold or the
    contour does not cross a corresponding pair of half axes.
    """
    field = np.asarray(x_hii, dtype=np.float64)
    if field.ndim != 3:
        raise ValueError(f"x_hii must be 3-D, got shape {field.shape}")
    cx, cy, cz = (int(value) for value in center)
    axes: list[float] = []
    for axis in range(3):
        if axis == 0:
            positive = field[cx:, cy, cz]
            negative = field[cx::-1, cy, cz]
        elif axis == 1:
            positive = field[cx, cy:, cz]
            negative = field[cx, cy::-1, cz]
        else:
            positive = field[cx, cy, cz:]
            negative = field[cx, cy, cz::-1]
        plus = _one_sided_contour_radius(positive, threshold, cell_width)
        minus = _one_sided_contour_radius(negative, threshold, cell_width)
        axes.append(float(np.nanmean([plus, minus])) if np.isfinite([plus, minus]).any() else float("nan"))
    return tuple(axes)  # type: ignore[return-value]


def relative_axis_asymmetry(radii: Iterable[float]) -> float:
    """Return ``(max(Ri) - min(Ri)) / mean(Ri)`` for finite positive radii."""
    values = np.asarray(tuple(radii), dtype=np.float64)
    values = values[np.isfinite(values) & (values > 0.0)]
    if values.size < 2:
        return float("nan")
    return float((values.max() - values.min()) / values.mean())


__all__ = ["directional_radius_50", "relative_axis_asymmetry", "volume_equivalent_radius"]
