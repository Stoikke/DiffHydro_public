import numpy as np
import pytest

from diffhydro.utils.diagnostics.stromgren import (
    directional_radius_50,
    relative_axis_asymmetry,
    volume_equivalent_radius,
)


def test_volume_equivalent_radius_counts_fractional_ionization():
    field = np.zeros((4, 4, 4))
    field[0, 0, 0] = 0.5
    expected = (3.0 * 0.5 / (4.0 * np.pi)) ** (1.0 / 3.0)
    assert volume_equivalent_radius(field, 1.0) == pytest.approx(expected)


def test_directional_r50_interpolates_all_axes_and_measures_asymmetry():
    n, center = 9, 4
    coordinates = np.indices((n, n, n), dtype=float)
    radius = np.sqrt(sum((coordinates[axis] - center) ** 2 for axis in range(3)))
    # x_HII reaches 0.5 at r=2 cells on every coordinate axis.
    field = np.clip(1.0 - radius / 4.0, 0.0, 1.0)
    radii = directional_radius_50(field, 1.0, (center, center, center))
    np.testing.assert_allclose(radii, (2.0, 2.0, 2.0), rtol=0.0, atol=1e-12)
    assert relative_axis_asymmetry(radii) == pytest.approx(0.0, abs=1e-12)

    stretched = list(radii)
    stretched[0] = 3.0
    assert relative_axis_asymmetry(stretched) == pytest.approx(3.0 / 7.0, abs=1e-12)
